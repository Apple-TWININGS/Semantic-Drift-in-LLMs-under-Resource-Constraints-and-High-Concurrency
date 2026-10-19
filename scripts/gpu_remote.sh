# 在 GPU 实例上执行的脚本：解包仓库、装依赖、跑 E25/E26
set -uo pipefail
WORK=/root/gpu_driftlab
BUNDLE=/root/gpu_driftlab/repo.bundle
mkdir -p "$WORK"
cd "$WORK"

if [ ! -d repo/.git ]; then
  git clone repo.bundle repo 2>/dev/null || { echo "bundle 解包失败"; exit 1; }
fi
cd repo

echo "== 环境 =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"

echo "== 依赖（失败不中断）=="
pip install -q --disable-pip-version-check transformers accelerate 2>&1 | tail -2
pip install -q --disable-pip-version-check torchao 2>&1 | tail -2
pip install -q --disable-pip-version-check bitsandbytes 2>&1 | tail -2

echo "== E25 batch invariance =="
python experiments/gpu/e25_batch_invariance.py --model Qwen/Qwen2.5-0.5B-Instruct --dtype bfloat16 \
  --out results/gpu/e25_batch.json || echo "E25 failed"

echo "== E26 real quant kernels =="
python experiments/gpu/e26_real_quant.py --model Qwen/Qwen2.5-0.5B-Instruct --dtype float16 \
  --out results/gpu/e26_realquant.json || echo "E26 failed"

echo "== 完成 =="
ls -lh results/gpu/ 2>/dev/null || true

#!/bin/bash
# What the GPU machine runs now. Edit, push, rerun the notebook's one cell. Runs in one round share the GPU.
cd "$(dirname "$0")/.."; export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
ROUND=r1; mkdir -p /content/out/$ROUND
run() { name=$1; shift; python -u scripts/train_loop.py --out /content/out/$ROUND/$name --batch 256 --pool 60000 --helpers 3 "$@" > /content/out/$ROUND/$name.log 2>/content/out/$ROUND/$name.err & }
nproc; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run base --minutes 10 --lr 1.5e-3
run wide --minutes 10 --lr 1e-3 --width 224
run no_writes --minutes 10 --lr 1.5e-3 --no-writes
while [ -n "$(jobs -r)" ]; do sleep 45; echo "== $(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"; for f in /content/out/$ROUND/*.log; do echo "$(basename $f .log): $(tail -n 1 $f | cut -c1-420)"; done; done
for f in /content/out/$ROUND/*.err; do grep -vi warn $f | tail -n 3; done
echo ALL DONE

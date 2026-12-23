#!/bin/bash
# What the GPU machine runs now. The notebook's cell picks up every push that changes this file. Runs in one round share the GPU.
cd "$(dirname "$0")/.."; export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
ROUND=r1; mkdir -p /content/out/$ROUND
run() { name=$1; shift; python -u scripts/train_loop.py --out /content/out/$ROUND/$name --batch 128 --pool 40000 --helpers $(( $(nproc) > 8 ? 3 : 1 )) "$@" > /content/out/$ROUND/$name.log 2>/content/out/$ROUND/$name.err & }
nproc; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run base --minutes 10 --lr 1.5e-3
run no_writes --minutes 10 --lr 1.5e-3 --no-writes
run written_only --minutes 10 --lr 1.5e-3 --written-only --thoughts 4 --steps 8
while [ -n "$(jobs -r)" ]; do sleep 60; echo "== $(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"; for f in /content/out/$ROUND/*.log; do echo "$(basename $f .log): $(tail -n 1 $f | cut -c1-420)"; done; done
for f in /content/out/$ROUND/*.err; do grep -vi warn $f | tail -n 3; done
echo ALL DONE

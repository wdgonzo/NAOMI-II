#!/bin/bash
# What the GPU machine runs now. Runs in one round share the GPU and one prepared set of puzzles and story questions.
cd "$(dirname "$0")/.."; export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROUND=r7; DATA=/content/mixed_v7.pkl; O=/content/out/$ROUND; mkdir -p $O
# the stories are for research use only: fetched where they are used, never kept in this repository
[ -d /content/FairytaleQAData ] || git clone -q --depth 1 https://github.com/uci-soe/FairytaleQAData /content/FairytaleQAData
[ -f /content/stories.pkl ] || python -u scripts/stories.py --read /content/FairytaleQAData --helpers $(nproc) --out /content/stories.pkl 2>/dev/null
[ -f $DATA ] || python -u scripts/train_loop.py --data $DATA --pool 40000 --warm 15000 --stories /content/stories.pkl --each 8 --helpers $(nproc) 2>/dev/null
run() { name=$1; shift; python -u scripts/train_loop.py --data $DATA --out $O/$name --batch 48 --share 0.5 --minutes 100 --lr 8e-4 "$@" > $O/$name.log 2>$O/$name.err & }
run written --written-only --thoughts 4 --steps 8 --init runs/loop_2026-12-23/best.pt
sleep 150        # one at a time into memory
run one_step --one-step
wait
for f in $O/*.err; do grep -vi warn $f | tail -n 3; done
echo ALL DONE

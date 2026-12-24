#!/bin/bash
# What the GPU machine runs now: short runs that answer one question each, one after the other on a free GPU.
cd "$(dirname "$0")/.."; export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROUND=r8; DATA=/content/mixed_v8b.pkl; O=/content/out/$ROUND; mkdir -p $O
[ -d /content/FairytaleQAData ] || git clone -q --depth 1 https://github.com/uci-soe/FairytaleQAData /content/FairytaleQAData
[ -f /content/stories.pkl ] || python -u scripts/stories.py --read /content/FairytaleQAData --helpers $(nproc) --out /content/stories.pkl 2>/dev/null
[ -f $DATA ] || python -u scripts/train_mind.py --data $DATA --pool 40000 --warm 15000 --stories /content/stories.pkl --each 8 --helpers $(nproc) 2>/dev/null
run() { name=$1; shift; python -u scripts/train_mind.py --data $DATA --out $O/$name --share 0.5 --honest --written-only --thoughts 4 "$@" > $O/$name.log 2>$O/$name.err; }
run every_step --minutes 10 --batch 48 --steps 8 --lr 1e-3                      # 1. from nothing, the old way ...
run once --once --minutes 10 --batch 96 --steps 8 --lr 1e-3                     #    ... and reading once, for the same time
run quarter --once --minutes 10 --batch 96 --steps 8 --lr 1e-3 --of-stories 0.25        # 2. does more text help: a quarter of it against all
run wide --once --minutes 10 --batch 96 --steps 8 --lr 1e-3 --width 256         # 3. does a larger one help
for m in every_step once quarter wide; do for w in "" normal careful; do echo "## $m $w"; python -u scripts/check_stories.py $O/$m/best.pt $DATA --n 700 --worth "$w" 2>/dev/null; done; done > $O/stories.txt
for f in $O/*.err; do grep -vi warn $f | tail -n 3; done
echo ALL DONE

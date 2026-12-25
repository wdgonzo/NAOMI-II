#!/bin/bash
# Is it the examples or the way it is built? The same few worlds, three minds: as it is; one that reads everything again after every step; the old one, whose
# words see its thoughts all the time. DATA is made with: train_mind.py --data F --among order facts ...
cd "$(dirname "$0")/.."; export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O=/content/out/${ROUND:-trial}; mkdir -p $O
run() { name=$1; shift; python -u scripts/train_mind.py --data $DATA --out $O/$name --among order facts --honest --written-only --thoughts 4 --steps 8 --test-size 400 "$@" > $O/$name.log 2>$O/$name.err; tail -n 1 $O/$name.log | cut -c1-900; tail -n 2 $O/$name.err; }
run as_it_is --minutes 12 --once --back 2 --dials --batch 96 --lr 1e-3
run every_step --minutes 12 --once --back 1 --dials --batch 96 --lr 1e-3
run old_way --minutes 18 --batch 48 --lr 8e-4
echo ALL DONE

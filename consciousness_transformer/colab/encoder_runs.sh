#!/bin/bash
# The net that sees the form of a sentence only, on a small GPU: does it offer every way to read a sentence, does it follow a grammar table
# it has never met, and do more languages help with that? The training set is made once (scripts/train_trees.py --cache) and brought along.
cd "$(dirname "$0")/.."; export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
O=/content/out/form; S=/content/encset; mkdir -p $O
run() { name=$1; shift; python -u scripts/train_trees.py --cache $S/set --plain --hidden 200 --batch 4000 --lr 3e-3 --epochs 60 --measure 4 --out $O/$name "$@" > $O/$name.log 2>$O/$name.err; }
run trial --minutes 0.7 --languages en --measure 0 || { tail -5 $O/trial.err; exit 1; }     # the whole way through, once, before anything long
grep -q "^epoch" $O/trial.log || { echo "THE TRIAL DID NOT TRAIN"; tail -5 $O/trial.err; exit 1; }
echo TRIAL FINE
run many --minutes 10 &
run two --minutes 10 --languages en es &
wait
for m in many two; do for g in "" "--grammar en"; do echo "## $m $g"; python scripts/train_trees.py --cache $S/apart --device cpu --score $O/$m/best.pt $g 2>/dev/null; done; done > $O/apart.txt
echo ALL DONE
